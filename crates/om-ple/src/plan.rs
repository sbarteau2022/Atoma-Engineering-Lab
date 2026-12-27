//! One task, start to end: the plan the loop runs, the ports it runs on, and
//! the words `done` carries.
//!
//! Provenance: written in this repository (packet PLE-1, 2026-12-22). No
//! source file is carried. The loop is `om-harness`'s, unchanged.
//!
//! The run stops `margin` before the evaluator would stop it: the loop
//! then asks for a summary, which has until `CLOSING` before the end (a
//! twentieth of the limit, where that is less). What the task leaves in its
//! container counts whatever `done` says.

use crate::board::Board;
use crate::coordinate::{ANSWER_MILLIS, MAX_REDESIGNS};
use crate::delegate::{Packet, Role};
use crate::deliverables::{self, Watch};
use crate::egress::Proxies;
use crate::gate::{FinishGate, FINISH_GATE};
use crate::mcp::McpClient;
use crate::model::{Settings, StreamPort};
use crate::session::{Session, Task};
use crate::tools::{PleTools, Seat};
use om_coord::SpoolEndpoint;
use om_harness::agent::BusPort;
use om_harness::ir::harness::{Capability, CapabilitySet};
use om_harness::ir::harness_loop::{
    ArchivePolicy, AttemptPolicy, CoordPolicy, FinishVerifier, LoopBudget, LoopOutcome, LoopPlan,
    LoopPlanParts, LoopTexts, OnSilence, ParamDecl, ParamType, RetryPolicy, RunPolicy, Sampling,
    TokenCeiling, ToolDecl, ToolOffer, ToolTarget,
};
use om_harness::{
    run_loop_ports, DirStore, Engine, EnginePort, Executor, LoopLog, LoopPorts, ModelPort, Reading,
    RunControl, ToolExecutor,
};
use om_harness_model::coord_run::propose_tool;
use om_harness_model::journal::{FileJournal, FILE_JOURNAL};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Time kept at the very end to send `done`.
const CLOSING: Duration = Duration::from_secs(15);
/// A task that states no limit still gets one.
const NO_LIMIT: Duration = Duration::from_secs(12 * 3600);
const MAX_TURNS: u32 = 1000;
const MAX_TOOL_CALLS: u32 = 10_000;
/// A longer list of applications' tools is left out of the prompt; the model
/// finds them with `mcp_find`.
const MAX_CATALOGUE_BYTES: usize = 60_000;

const SYSTEM: &str = "\
You are a senior engineer finishing a real piece of engineering work on your own, inside the task's Linux container. \
Nobody can answer questions: decide, state your assumption, and go on. Act through tool calls.

How to work:
1. Read the whole task and list every deliverable, with its path, format, units and acceptance criteria. Look at every input file the task names before you rely on it; open drawings and pictures if you can look at them, and otherwise extract their text and geometry with programs.
2. Never do arithmetic in your head. Enter each value you read as a given in the calc tool, with its source, and work every engineering quantity there as a line with its unit; recheck each result you hand in by a second route, and run open before you finish. Use programs for data handling, geometry and files; keep scripts in files so they can be fixed and run again. Check units, signs, coordinate systems and orders of magnitude.
3. Use the standards, tools and applications the task names. If one is missing, look for it before you replace it, and say so when you do.
4. Write a first complete version of each deliverable early, at the exact path asked for, then improve it. Work that is not in the named file does not count.
5. Before you end, open each deliverable again as its reader would: it exists, it parses, it is complete, its numbers agree with each other and with the inputs, and it meets each criterion of the task. Fix what does not.

Long commands: give bash a timeout, or start them in the background with their output in a file. \
Long tasks: older messages may be archived, so keep your findings, decisions and remaining steps in a notes file outside the deliverables' folder and read it when you lose the thread. \
Do not repeat a call that failed without changing something. Never invent data, results or citations; if something could not be done, say so in the deliverable and in your summary.

When everything is done and checked, call finish on its own. Its summary is the final answer a grader reads: give the results asked for with their values and units, the files written, the key assumptions and anything left undone.";

/// Added to [`SYSTEM`] for a lead that may give work out.
const LEAD: &str = "

You are the principal engineer and lead a brigade: engineers who do scoped packages, QA who certifies each package, and an independent auditor. You alone have a shell, and you alone put anything in the real folder.
1. Read the task and its inputs, settle which source governs where two disagree, and file the master situation report with sitrep. Keep it true: file it again when a given, a decision or a finding changes.
2. Give work out with delegate only when parts are large and independent; do small or tightly linked work yourself, because every engineer reads its inputs again. An engineer sees only the brief, the objective, and the givens and requirements you name, and has no shell: it writes text, data and program files. Give each file one owner and each package a check that fails when the files are wrong.
3. Integrate certified packages one at a time. Give a returned package out again under its name, or do it yourself.
4. Before you finish, call audit on the files as they are. Fix what is right in the findings and audit again; any change to a deliverable after an audit needs a new one.
You stay responsible for the whole: check what comes back against the inputs, and resolve disagreements by going to the source.";

/// What every subagent is told.
const CHILD: &str = "\
You are an engineer on a team doing real engineering work. Act through tool calls; nobody can answer questions, but a coordinator may write to you, and what it says is to be followed. You have no shell.

- Do the package you are given and nothing else. Read every input it rests on before you rely on it.
- Never do arithmetic in your head: work every engineering quantity in the calc tool, each value you read entered as a given with its source, and recheck results by a second route.
- Never invent data, results or citations. Do not take a value you were given on trust when the inputs show it wrong: say so.
- Do not repeat a call that failed without changing something. If you are stuck, stop, work out what failed and why, and take another approach. When the harness asks you to propose one, use the propose tool.
- If the package cannot be done as it is given, call finish with a summary that starts with BLOCKED and says what is wrong and what you would need.

Call finish on its own. Its summary is your report: under 700 words, with results, units, the document each rests on, the files written, and what is doubtful or undone.";

const ENGINEER: &str = "

Write only the files your package owns and your scratch folder. When you call finish the harness runs the package's check on your files; if it fails you are shown why. A colleague then checks your work. Do not write anything to please the check: placeholders, unfinished parts and hard-coded results are found and returned.";

const QA: &str = "

You are QA. You did not write this package and you change nothing in it. Read its files, call run_check, and judge two things: that everything in it is genuine (no invented data, placeholder, unfinished part, or result written in by hand where it should be worked), and that it fits the real folder as it stands (paths, formats, names, units, what it rests on). Work key numbers again yourself. Then call certify with your verdict and every fault you found, and finish.";

const AUDIT: &str = "

You are an independent, adversarial auditor. You did not do this work and are told nothing of how it was done. Try to show that it is wrong: read the task for every requirement, read the inputs yourself, work the key numbers again from the sources, and compare them with the files. Look for missed requirements, superseded sources used, wrong units, signs and formats, files that do not agree with each other, and claims with nothing behind them. Report faults only; do not propose or make fixes. File everything with file_findings in one call, repeat each earlier finding with its status as the files now show it, then finish.";

/// How long before the end of the task the work stops.
fn margin(limit: Duration) -> Duration {
    (limit / 5).min(Duration::from_secs(90))
}

/// The clock of one run, and whether the evaluator has ended the task.
struct Clock {
    session: Session,
    started: Instant,
    /// When the work stops and the summary is asked for.
    work_ends: Instant,
    cutoff: Instant,
}

impl RunControl for Clock {
    fn read(&mut self) -> Reading {
        Reading {
            elapsed_millis: u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX),
            cancelled: self.session.over(),
        }
    }

    fn pause(&mut self, millis: u64) {
        let now = Instant::now();
        // A wait before a retry never eats the time kept for the summary:
        // it stops when the work does, and after that takes a tenth of what
        // is left at most.
        let end = if now < self.work_ends {
            self.work_ends
        } else {
            now + self.cutoff.saturating_duration_since(now) / 10
        };
        let until = (now + Duration::from_millis(millis)).min(end);
        while !self.session.over() {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            std::thread::sleep(left.min(Duration::from_millis(200)));
        }
    }
}

fn param(name: &str, ty: ParamType, description: &str) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty,
        description: description.as_bytes().to_vec(),
        required: true,
        default: None,
        format: None,
    }
}

const SUMMARY: ParamType = ParamType::Str { max_bytes: 32_768 };

fn finish_tool(child: bool) -> ToolDecl {
    let summary = |about: &str| ParamDecl {
        required: false,
        ..param("summary", SUMMARY, about)
    };
    let text = |name, about: &str| param(name, ParamType::Str { max_bytes: 4096 }, about);
    let (description, params): (&[u8], _) = if child {
        (
            b"Hand in your work and end. Call it alone. Each call is an attempt; if a check finds faults you are shown them and the work goes on. A later attempt says which attempt it answers, what made that one fail and what it changes; the same approach twice is refused.",
            vec![
                param("answers", ParamType::Int { lo: 0, hi: 1_000_000 }, "The number of the attempt this one answers, from 1; 0 for the first attempt."),
                text("cause", "What made the answered attempt fail, and where. Anything for the first attempt."),
                text("changes", "What this attempt does differently from the one it answers. Anything for the first attempt."),
                summary("Your report. Always give it."),
            ],
        )
    } else {
        (
            b"End the task. Call it alone, once every deliverable is written and checked. Nothing can be changed after it.",
            vec![summary("The final answer: the results with values and units, the files written, the assumptions, anything left undone. Always give it.")],
        )
    };
    ToolDecl {
        offer: ToolOffer {
            name: b"finish".to_vec(),
            description: description.to_vec(),
            params,
        },
        target: ToolTarget::Finish,
    }
}

fn recall_tool() -> ToolDecl {
    let number = |lo| ParamType::Int { lo, hi: 1_000_000 };
    ToolDecl {
        offer: ToolOffer {
            name: b"recall".to_vec(),
            description: b"Read back one archived message exactly as it was. The archive notices say which archives exist and how many messages each holds.".to_vec(),
            params: vec![
                param("archive", number(1), "The archive number, from 1."),
                param("message", number(0), "The message in that archive, from 0."),
            ],
        },
        target: ToolTarget::Recall,
    }
}

/// The task as the model reads it. A subagent is told nothing of time.
fn task_text(task: &Task, packet: Option<&Packet>, tools: &PleTools, work: Duration) -> String {
    let mut text = match packet {
        None => format!(
            "{}\n\n---\nWorking directory: {}\nTime for the work: about {} minutes.\n",
            task.instruction,
            task.workdir,
            work.as_secs() / 60
        ),
        Some(packet) => {
            let writes = match (packet.role, packet.owns.as_slice()) {
                (Role::Engineer, []) => {
                    "only your scratch folder; report what you find".to_string()
                }
                (Role::Engineer, owns) => owns.join(", "),
                _ => "only your scratch folder".to_string(),
            };
            format!(
                "{}\n\n---\nWorking directory: {}\nYou may write: {writes}\nYour scratch folder: {}\n",
                packet.brief,
                task.workdir,
                packet.scratch()
            )
        }
    };
    let catalogue = tools.catalogue();
    if catalogue.len() > MAX_CATALOGUE_BYTES {
        text.push_str("The task has its own applications with many tools; find them with mcp_find and call them with mcp_call.\n");
    } else if !catalogue.is_empty() {
        text.push_str("The task's own applications and their tools (see mcp_find for arguments, call them with mcp_call):\n");
        text.push_str(&catalogue);
    }
    text
}

fn texts(child: bool) -> LoopTexts {
    let (time_up, idle): (&[u8], &[u8]) = if child {
        (
            b"The work stops here and no more calls are made. Reply with your report: what is done, what is not, and what you found.",
            b"You made no tool call. Go on with the work by making one, or call finish with your report.",
        )
    } else {
        (
            b"The time is up and no more calls are made. Reply with the final answer: the results with values and units, the files written, the assumptions, anything left undone.",
            b"You made no tool call. Go on with the work by making one, or call finish with the final answer if every deliverable is written and checked.",
        )
    };
    LoopTexts {
        // Never shown to a subagent: its plan warns of nothing.
        time_warning: b"Notice: little time is left. Make sure every deliverable is written at its path, check them, then call finish.".to_vec(),
        time_up: time_up.to_vec(),
        idle_continue: idle.to_vec(),
        repeat_warning: b"Notice: you have repeated the same call several times with the same result. Try something different.".to_vec(),
        truncated: b"Your last reply was cut off by the output limit and no call in it was run. Go on in smaller steps; write a long file in parts.".to_vec(),
    }
}

fn plan(
    system: String,
    task: String,
    settings: &Settings,
    work: Duration,
    mut tools: Vec<ToolDecl>,
    capabilities: CapabilitySet,
    packet: Option<&Packet>,
) -> Result<LoopPlan, String> {
    let wall_millis = u64::try_from(work.as_millis())
        .unwrap_or(u64::MAX)
        .clamp(1_000, 86_400_000);
    let child = packet.is_some();
    tools.insert(0, finish_tool(child));
    tools.push(recall_tool());
    if child {
        tools.push(propose_tool());
    }
    let max_output_tokens = settings.max_output;
    LoopPlan::new(LoopPlanParts {
        system: system.into_bytes(),
        task: task.into_bytes(),
        tools,
        // The port sends a temperature of 0 and leaves the lead's, and every
        // top_p, to the endpoint.
        sampling: Sampling {
            temperature_milli: if child { 0 } else { 1000 },
            top_p_milli: 1000,
            max_output_tokens,
            seed: None,
        },
        budget: LoopBudget {
            max_turns: MAX_TURNS,
            max_tool_calls: MAX_TOOL_CALLS,
            tokens: TokenCeiling::Unlimited,
            wall_millis,
            warn_remaining_millis: if child {
                0
            } else {
                (wall_millis / 5).min(600_000)
            },
            summary_max_tokens: 8192.min(max_output_tokens),
            idle_turn_limit: 3,
            repeat_limit: 3,
            model_call_wall_millis: 25 * 60 * 1000,
            window_stop_permille: 950,
        },
        retry: RetryPolicy {
            max_attempts: 14,
            first_wait_millis: 2000,
            max_wait_millis: 60_000,
        },
        texts: texts(child),
        notices: Vec::new(),
        result_clip_bytes: 30_000,
        capabilities,
        archive: Some(ArchivePolicy {
            trigger_permille: 800,
            keep_recent_turns: 10,
            pointer_text: b"Earlier messages of this task were archived unchanged to keep the context small. Use recall to read one back.".to_vec(),
        }),
        verifier: Some(FinishVerifier {
            name: FINISH_GATE.to_vec(),
        }),
        policy: RunPolicy {
            hooks: true,
            prefix_stable: true,
            attempts: child.then_some(AttemptPolicy { stall_limit: 2 }),
            coord: packet.map(|p| CoordPolicy {
                agent: p.agent().into_bytes(),
                answer_wait_millis: ANSWER_MILLIS,
                on_silence: OnSilence::Own,
                max_redesigns: MAX_REDESIGNS,
                same_approach_limit: 2,
                nudges: true,
            }),
            ..RunPolicy::default()
        },
    })
    .map_err(|e| e.to_string())
}

/// What every agent of one task shares.
pub struct Desk {
    pub session: Session,
    pub task: Task,
    pub settings: Settings,
    pub key: String,
    pub proxies: Proxies,
    /// The directory of the task's records, one below it for each run.
    pub records: PathBuf,
    /// The lead's master report, the packages and the audit.
    pub board: Board,
    /// The files the task asks for that were not there when it opened.
    pub deliverables: Vec<String>,
    /// Runs opened so far.
    pub runs: AtomicU64,
    /// Coordinated groups opened so far.
    pub groups: AtomicU64,
    /// Documents read so far.
    pub documents: AtomicU64,
}

/// What a run came to.
pub struct Ended {
    /// Whether it ended with a finish that was taken.
    pub finished: bool,
    /// The outcome in words.
    pub how: String,
    pub summary: String,
}

/// Closes a run's journal and leaves it under the name `om-harness-model`
/// reads a run back by: `loop.log`, or `loop.partial.log` for a run that ended
/// in an error. A record is evidence and not the work: what is wrong with it
/// is said in the log.
fn close_record(session: &Session, dir: &Path, journal: FileJournal, log: &LoopLog, whole: bool) {
    let (name, head) = if whole {
        ("loop.log", "loop.head")
    } else {
        ("loop.partial.log", "loop.partial.head")
    };
    let at = dir.join(FILE_JOURNAL);
    let closed = journal
        .finish(log, &at)
        .map_err(|e| e.to_string())
        .and_then(|sum| {
            std::fs::rename(&at, dir.join(name))
                .and_then(|()| std::fs::write(dir.join(head), format!("{sum}\n")))
                .map_err(|e| e.to_string())
        });
    if let Err(e) = closed {
        session.log(&format!("om-ple: the run's record was not closed: {e}"));
    }
}

/// Runs the task and gives the final answer. An `Err` is a run that made no
/// answer, in words.
pub fn run_task(mut desk: Desk) -> Result<String, String> {
    let limit = desk
        .task
        .limits
        .agent_timeout_sec
        .map_or(NO_LIMIT, Duration::from_secs)
        .min(Duration::from_secs(86_400));
    // A path that holds something already is an input (packet DELIV-1).
    let named = deliverables::named(&desk.task.instruction, &desk.task.workdir);
    desk.deliverables = deliverables::missing(&desk.session, &named).unwrap_or_else(|e| {
        desk.session.log(&format!("om-ple: {e}"));
        named
    });
    if desk.settings.readers.is_none() {
        desk.session
            .log("om-ple: the document readers are not installed; read_document is not offered");
    }
    let desk = Arc::new(desk);
    let ended = run_agent(&desk, None, limit, None)?;
    if ended.summary.is_empty() {
        return Err(format!(
            "the run ended with no summary (outcome={}); what it wrote is in the working directory.{}",
            ended.how,
            deliverables::status(&desk.session, &desk.deliverables)
        ));
    }
    Ok(ended.summary)
}

/// Runs one agent for at most `limit`: the lead, or a subagent on `packet`
/// with its end of the coordinator's bus.
pub fn run_agent(
    desk: &Arc<Desk>,
    packet: Option<&Packet>,
    limit: Duration,
    mut bus: Option<SpoolEndpoint>,
) -> Result<Ended, String> {
    let started = Instant::now();
    let (task, settings) = (&desk.task, &desk.settings);
    let session = &match packet {
        Some(packet) => desk.session.for_child(&packet.agent()),
        None => desk.session.clone(),
    };
    let work = limit - margin(limit);
    let cutoff = started + limit.saturating_sub(CLOSING.min(limit / 20));

    let mut servers = Vec::new();
    let mut lost = String::new();
    if packet.is_none_or(|p| p.apps && p.role == Role::Engineer) {
        for server in &task.mcp_servers {
            match McpClient::open(session.clone(), server.clone()) {
                Ok(client) => servers.push(client),
                Err(e) => {
                    let said = format!("the application {:?} did not answer: {e}", server.name);
                    session.log(&format!("om-ple: {said}"));
                    lost.push_str(&format!("Note: {said}\n"));
                }
            }
        }
    }
    // The lead watches the files the task asks for (packet DELIV-1). A
    // subagent writes what its packet says.
    let watched = packet.is_none() && !desk.deliverables.is_empty();
    let watch = watched.then(|| Watch::new(desk.deliverables.clone(), started, work));
    let transport = PleTools::new(
        session.clone(),
        task.limits,
        &task.workdir,
        servers,
        Seat {
            images: settings.images,
            ends: started + work,
            packet: packet.cloned(),
            desk: desk.clone(),
            watch,
        },
    )?;
    let mut task_text = task_text(task, packet, &transport, work) + &lost;
    if watched {
        task_text.push_str(&format!(
            "Files the task asks for, which do not exist yet: {}. Write a first complete version of each within the first quarter of the time, then improve it; the harness checks, and refuses a finish while one is missing.\n",
            desk.deliverables.join(", ")
        ));
    }
    let declared = transport.declarations();
    let shelf = transport.shelf();
    let walls = transport.walls();
    let executor = ToolExecutor::new(transport).map_err(|e| e.to_string())?;
    let grants = executor
        .tools()
        .iter()
        .zip(walls)
        .map(|(tool, max_wall_millis)| Capability {
            executor: executor.identity(),
            tool: *tool,
            max_calls: MAX_TOOL_CALLS,
            max_wall_millis,
            max_output_bytes: 16 << 20,
        })
        .collect();
    let grants = CapabilitySet::new(grants).map_err(|e| e.to_string())?;
    let system = match packet.map(|p| p.role) {
        Some(Role::Engineer) => [CHILD, ENGINEER].concat(),
        Some(Role::Qa) => [CHILD, QA].concat(),
        Some(Role::Auditor) => [CHILD, AUDIT].concat(),
        None if settings.subagents > 0 => [SYSTEM, LEAD].concat(),
        None => SYSTEM.to_string(),
    };
    let plan = plan(system, task_text, settings, work, declared, grants, packet)?;

    let mut model = StreamPort::new(
        settings.clone(),
        &desk.key,
        &desk.proxies,
        session.clone(),
        shelf,
        Some(cutoff),
    )?;
    let engine = Engine::without_executor()
        .attach(executor)
        .map_err(|e| e.to_string())?;
    let mut tools = EnginePort::new(&engine);
    let mut clock = Clock {
        session: session.clone(),
        started,
        work_ends: started + work,
        cutoff,
    };
    let run = desk.runs.fetch_add(1, Ordering::Relaxed);
    let record = desk.records.join(run.to_string());
    let mut store = DirStore::open(record.join("store")).map_err(|e| e.to_string())?;
    std::fs::write(record.join("plan.bin"), plan.encode())
        .map_err(|e| format!("the run's plan cannot be recorded: {e}"))?;
    let mut journal = FileJournal::create(&record.join(FILE_JOURNAL)).map_err(|e| e.to_string())?;
    let agent = packet.map_or("lead".to_string(), Packet::agent);
    desk.board.note(
        "run",
        &[
            ("agent", &agent),
            ("record", &run.to_string()),
            ("model", &settings.model),
        ],
    )?;
    session.log(&format!(
        "om-ple: run opens (record={run}, model={}, identity={}, work_sec={}, tools={})",
        settings.model,
        model.identity(),
        work.as_secs(),
        plan.parts().tools.len()
    ));
    let mut gate = FinishGate::new(desk.clone(), packet.cloned(), started + work);
    let ran = run_loop_ports(
        &plan,
        &mut model,
        &mut tools,
        &mut clock,
        &mut store,
        LoopPorts {
            verifier: Some(&mut gate),
            bus: bus.as_mut().map(|b| b as &mut dyn BusPort),
            journal: Some(&mut journal),
            ..LoopPorts::default()
        },
    );
    let log = ran.as_ref().map_or_else(|abort| &abort.log, |run| &run.log);
    close_record(session, &record, journal, log, ran.is_ok());
    let run = ran.map_err(|e| e.to_string())?;
    session.log(&format!(
        "om-ple: run closes (outcome={:?}, turns={}, tool_calls={}, tokens={}, faults={})",
        run.outcome,
        run.turns,
        run.tool_calls,
        run.tokens,
        run.faults.len()
    ));
    let summary = run.summary.map(|(_, bytes)| bytes).unwrap_or_default();
    Ok(Ended {
        finished: run.outcome == LoopOutcome::Finished,
        how: format!("{:?}", run.outcome),
        summary: String::from_utf8_lossy(&summary).into_owned(),
    })
}
